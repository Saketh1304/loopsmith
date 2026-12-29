"""The benchmark (phase 5): how many Spring Boot tasks loopsmith can solve.

It runs the real `loopsmith` command on each task and scores the result with
tests the agent never sees (decision 94). It is a separate program that uses
loopsmith, not a part of it: `pip install loopsmith` does not include it.

    python -m benchmark check            are the tasks themselves right?
    python -m benchmark run --model ...  run loopsmith on them and score it

See benchmark/README.md for what a task looks like.
"""
