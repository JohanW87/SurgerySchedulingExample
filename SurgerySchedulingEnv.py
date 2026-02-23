import gymnasium as gym
import numpy as np
from gymnasium import spaces
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.utils import get_action_masks
import plotly.express as px
import pandas as pd
import matplotlib.pyplot as plt

class SurgerySchedulingEnv(gym.Env):
    metadata = {"render_modes": ["human", "ansi", "plotly"], "render_fps": 2}

    def __init__(self, render_mode=None):
        super(SurgerySchedulingEnv, self).__init__()
        self.render_mode = render_mode
        self._fig = None
        self._ax = None
        self.specialties = ["Ortho", "Cardio", "Neuro", "Onco", "Uro"]
        self.num_days = 3
        # Example: 5 surgeries on the waiting list, 3 available operating blocks
        self.num_surgeries = 15
        self.num_blocks = 6
        self.block_capacity = 480 # 8 hours in minutes
        
        # Action space: choose a (block, surgery) combination
        # We add a final action for 'stop/no-op'
        self.action_space = spaces.Discrete(self.num_blocks * self.num_surgeries + 1)
        
        # Observation space: remaining time per block and duration of each surgery
        self.observation_space = spaces.Dict({
            "block_capacities": spaces.Box(low=0, high=self.block_capacity, shape=(self.num_blocks,), dtype=np.float32),
            "surgery_durations": spaces.Box(low=30, high=240, shape=(self.num_surgeries,), dtype=np.float32),
            "scheduled_mask": spaces.MultiBinary(self.num_surgeries),
            "surgery_deadlines": spaces.Box(low=1, high=self.num_days, shape=(self.num_surgeries,), dtype=np.int32),
            "block_days": spaces.Box(low=1, high=self.num_days, shape=(self.num_blocks,), dtype=np.int32)
        })

    def get_action_mask(self):
        # Masking: prevent scheduling a surgery twice, overflowing the block, or specialty mismatch
        num_actions = self.num_blocks * self.num_surgeries + 1
        mask = np.ones(num_actions, dtype=bool)
        # Do not allow stop by default; enable only if no valid actions remain
        mask[self.num_blocks * self.num_surgeries] = False

        masked_scheduled = 0
        masked_capacity = 0
        masked_specialty = 0

        for block_idx in range(self.num_blocks):
            for surgery_idx in range(self.num_surgeries):
                action_idx = block_idx * self.num_surgeries + surgery_idx

                if self.state["scheduled_mask"][surgery_idx] == 1: # Already scheduled
                    mask[action_idx] = False
                    masked_scheduled += 1
                elif self.state["surgery_durations"][surgery_idx] > self.state["block_capacities"][block_idx]:
                    mask[action_idx] = False # Does not fit in this block
                    masked_capacity += 1
                elif self.surgery_specialties[surgery_idx] != self.block_specialties[block_idx]:
                    mask[action_idx] = False # Specialty mismatch
                    masked_specialty += 1

        # If no valid scheduling actions remain, allow the stop action
        if not mask[: self.num_blocks * self.num_surgeries].any():
            mask[self.num_blocks * self.num_surgeries] = True
        return mask

    def step(self, action):
        # Ensure action is a scalar (sb3 can return arrays)
        if isinstance(action, np.ndarray):
            action = int(action.item())
        else:
            action = int(action)

        # Stop action
        if action == self.num_blocks * self.num_surgeries:
            return self._get_obs(), -25, True, False, {}

        # Decode action into (block, surgery)
        block_idx = action // self.num_surgeries
        surgery_idx = action % self.num_surgeries
        duration = self.state["surgery_durations"][surgery_idx]
        
        # Check specialty match (safety check)
        if self.surgery_specialties[surgery_idx] != self.block_specialties[block_idx]:
            print(f"ERROR: Specialty mismatch for surgery {surgery_idx} in block {block_idx}")
            return self._get_obs(), -50, True, False, {"reason": "specialty_mismatch"}

        if duration > self.state["block_capacities"][block_idx]:
            return self._get_obs(), -50, True, False, {"reason": "capacity_exceeded"}

        self.state["block_capacities"][block_idx] -= duration
        self.state["scheduled_mask"][surgery_idx] = 1
        self.schedule_log.append({"Surgery": int(surgery_idx), "Block": int(block_idx), "Duration": float(duration)})

        # Reward: +100 for successful scheduling
        reward = 100
        # Penalty: -50 if the surgery is scheduled after the deadline
        if self.block_days[block_idx] > self.surgery_deadlines[surgery_idx]:
            reward -= 50
        
        # Check if we are done (all scheduled)
        done = np.all(self.state["scheduled_mask"] == 1)
        return self._get_obs(), reward, done, False, {}

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.surgery_specialties = np.random.choice(self.specialties, size=(self.num_surgeries,))
        self.block_specialties = np.random.choice(self.specialties, size=(self.num_blocks,))
        self.surgery_deadlines = np.random.randint(1, self.num_days + 1, size=(self.num_surgeries,))
        self.block_days = np.random.randint(1, self.num_days + 1, size=(self.num_blocks,))
        self.state = {
            "block_capacities": np.full((self.num_blocks,), float(self.block_capacity), dtype=np.float32),
            "surgery_durations": np.random.randint(60, 180, size=(self.num_surgeries,)).astype(np.float32),
            "scheduled_mask": np.zeros(self.num_surgeries, dtype=np.int8),
            "surgery_deadlines": self.surgery_deadlines.astype(np.int32),
            "block_days": self.block_days.astype(np.int32)
        }
        self.schedule_log = []
        return self._get_obs(), {}

    def get_schedule_df(self):
        if not self.schedule_log:
            return pd.DataFrame(columns=["Surgery", "Block", "Duration", "Start", "Finish"])

        df = pd.DataFrame(self.schedule_log)
        starts = []
        finishes = []
        block_offsets = {b: 0 for b in range(self.num_blocks)}
        for _, row in df.iterrows():
            start = block_offsets[row["Block"]]
            finish = start + row["Duration"]
            starts.append(start)
            finishes.append(finish)
            block_offsets[row["Block"]] = finish

        df["Start"] = starts
        df["Finish"] = finishes
        return df

    def render(self, mode=None):
        render_mode = mode or self.render_mode
        if render_mode is None:
            return None

        df = self.get_schedule_df()
        if render_mode == "plotly":
            if df.empty:
                return None
            fig = px.timeline(
                df,
                x_start="Start",
                x_end="Finish",
                y="Block",
                color="Surgery",
                title="Surgery Scheduling Gantt Chart"
            )
            fig.update_yaxes(autorange="reversed")
            fig.update_layout(xaxis_title="Time (minutes)")
            return fig

        if render_mode == "human":
            return self._render_matplotlib(df)

        if render_mode == "ansi":
            return self._render_text(df)

        raise ValueError("Unsupported render mode")

    def _render_matplotlib(self, df):
        if self._fig is None or self._ax is None:
            plt.ion()
            self._fig, self._ax = plt.subplots(figsize=(14, 4))
            self._fig.subplots_adjust(right=0.75)

        ax = self._ax
        ax.clear()
        ax.set_title("Surgery Scheduling environment")
        ax.set_xlabel("")
        ax.set_ylabel("Block")
        ax.set_xlim(0, self.block_capacity * self.num_days)
        ax.set_xticks([])
        ax.set_yticks(range(self.num_blocks))
        ax.set_yticklabels([
            f"Block {i} ({self.block_specialties[i]}, dag {self.block_days[i]})"
            for i in range(self.num_blocks)
        ])

        # Day layout: separators and labels
        for day in range(1, self.num_days + 1):
            x0 = (day - 1) * self.block_capacity
            ax.axvline(x0, color="#CCCCCC", linestyle="--", linewidth=1)
            ax.text(
                x0 + self.block_capacity / 2,
                -0.08,
                f"Day {day}",
                ha="center",
                va="top",
                fontsize=9,
                color="#666666",
                transform=ax.get_xaxis_transform()
            )

        # Draw all blocks as empty capacity (background)
        for block in range(self.num_blocks):
            day = int(self.block_days[block])
            x_offset = (day - 1) * self.block_capacity
            ax.barh(
                y=block,
                width=self.block_capacity,
                left=x_offset,
                height=0.4,
                color="#E0E0E0",
                edgecolor="#B0B0B0"
            )

        if not df.empty:
            for _, row in df.iterrows():
                day = int(self.block_days[int(row["Block"])])
                x_offset = (day - 1) * self.block_capacity
                ax.barh(
                    y=row["Block"],
                    width=row["Duration"],
                    left=row["Start"] + x_offset,
                    height=0.4
                )
                ax.text(
                    row["Start"] + x_offset + row["Duration"] / 2,
                    row["Block"],
                    f"S{int(row['Surgery'])}",
                    va="center",
                    ha="center",
                    color="white",
                    fontsize=8
                )

        # Show waiting list (right of the schedule)
        surgery_to_block = {item["Surgery"]: item["Block"] for item in self.schedule_log}
        x_text = 1.02
        y_text = 1.0
        line_step = 0.06

        ax.text(
            x_text,
            y_text,
            "Waiting list:",
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=8,
            family="monospace",
            color="black"
        )

        for idx, i in enumerate(range(self.num_surgeries), start=1):
            if self.state["scheduled_mask"][i] == 1:
                block = surgery_to_block.get(i, None)
                status = f"scheduled (block {block})"
                late = block is not None and self.block_days[block] > self.surgery_deadlines[i]
                color = "red" if late else "green"
            else:
                status = "open"
                late = False
                color = "black"

            spec = self.surgery_specialties[i]
            deadline = self.surgery_deadlines[i]
            dur = int(self.state["surgery_durations"][i])
            line = f"S{i} | {spec} | {dur}m | deadline day {deadline} | {status}"

            ax.text(
                x_text,
                y_text - line_step * idx,
                line,
                transform=ax.transAxes,
                va="top",
                ha="left",
                fontsize=8,
                family="monospace",
                color=color
            )

        self._fig.canvas.draw()
        self._fig.canvas.flush_events()
        plt.pause(0.001)
        return self._fig

    def _render_text(self, df):
        lines = ["Schedule:"]
        for block in range(self.num_blocks):
            block_df = df[df["Block"] == block].sort_values("Start")
            parts = [f"S{int(r.Surgery)}({int(r.Duration)}m)" for r in block_df.itertuples()]
            line = f"Block {block} (day {self.block_days[block]}): " + (" | ".join(parts) if parts else "(empty)")
            lines.append(line)
        surgery_to_block = {item["Surgery"]: item["Block"] for item in self.schedule_log}
        lines.append("Waiting list:")
        for i in range(self.num_surgeries):
            if self.state["scheduled_mask"][i] == 1:
                block = surgery_to_block.get(i, None)
                status = f"scheduled (block {block})"
                late = block is not None and self.block_days[block] > self.surgery_deadlines[i]
            else:
                status = "open"
                late = False
            spec = self.surgery_specialties[i]
            deadline = self.surgery_deadlines[i]
            dur = int(self.state["surgery_durations"][i])
            late_tag = " [LATE]" if late else ""
            lines.append(f"S{i} | {spec} | {dur}m | deadline day {deadline} | {status}{late_tag}")
        return "\n".join(lines)

    def _get_obs(self):
        return self.state

    def _get_current_block(self):
        # Simple logic: fill blocks one by one
        for i, cap in enumerate(self.state["block_capacities"]):
            if cap > 60: return i
        return self.num_blocks - 1