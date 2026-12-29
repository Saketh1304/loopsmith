# The benchmark

How many real Spring Boot tasks can loopsmith solve? Each task gives it a
small project and an issue, and scores the result with tests it never sees.

```
python -m benchmark check                  # are the tasks themselves right?
python -m benchmark run --model gemini-3.8-flash   # run loopsmith, score it
```

Both need Docker. The first use builds an image with Java 21, Maven and
Spring Boot (about 90 MB to download, a minute or two). `check` uses no
model. `run` uses your Gemini key and costs model calls, so it asks first.

## A task

A folder in `tasks/`, named for what it is about:

```
tasks/page-size/
  issue.md        what the agent is told
  project/        the starting project: pom.xml, src/main, src/test
  hidden/         the tests that decide, under src/test/java
  fix/            a right answer: only the changed files, under src/main
  expected.json   written by `check`; do not edit it
```

1. **project/**: copy `benchmark/spring/pom.xml` as its `pom.xml` and change
   the `artifactId`. You can leave libraries out but not add any, because
   the tests run without a network. A new library goes into
   `benchmark/spring/pom.xml`, for every task.
2. **issue.md**: write what a user or a teammate would report: what they
   did, what they expected and what happened. Do not name the class or the
   cause.
3. **hidden/**: test the behaviour in the issue, not one way of coding it.
   Anything a test relies on, such as a status code or a message, must be in
   the issue or in the existing code; otherwise a right answer can fail.
4. **fix/**: whole files, copied over the project. Only `src/main`: the
   scorer takes nothing else from the agent.
5. Run `python -m benchmark check page-size`.

Name test classes like `OrderTest` or `OrderTests`; Maven skips others.

## What `check` proves

The hidden tests fail on the starting project, and every test passes with
the fix. It writes the names of those tests to `expected.json`: the ones
that start passing, and the ones that must keep passing. `run` refuses a
task that changed after its check.

## How a run is scored

- The agent gets a git repository with the starting project and one commit.
  It works in loopsmith's sandbox, without a network, for at most 30 steps
  or 15 minutes.
- Its `src/main` goes into a fresh copy of the project, the hidden tests are
  added, and `mvn test` runs in a new container. Changes to `pom.xml` or to
  the tests are not used, so skipping tests gains nothing.
- **Solved** means every test in `expected.json` passed. A test that did not
  run has not passed.
- Each task runs three times (`--tries`), because a model does not give the
  same answer every time.
- A try that an overloaded model, a used-up quota or Docker stopped is not
  counted. After two of those in a row the benchmark stops.

`results/<date>/` keeps the summary and, for each try, the log, loopsmith's
report and the agent's changes.

To compare two set-ups, change one thing at a time. For example, this turns
off trimming and summaries:

```
python -m benchmark run --model gemini-3.8-flash --context-budget 0
```
