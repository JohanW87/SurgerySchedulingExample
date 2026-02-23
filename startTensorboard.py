from tensorboard import program

tb = program.TensorBoard()
tb.configure(argv=[None, "--logdir", "tensorboard_logs"])
url = tb.launch()
print(f"TensorBoard running at {url}")
input("Press Enter to stop TensorBoard...\n")