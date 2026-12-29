# The image the benchmark's tasks run in (decision 96): loopsmith's Java
# image plus every library and Maven plugin in pom.xml, so a plain
# `mvn test` works without a network.
#
# benchmark/spring_image.py builds it, and passes the Java image as BASE.

ARG BASE

# First stage: build and test the small project beside this file, which
# makes Maven download what it needs. Running a test matters: Maven only
# fetches its JUnit plugin when there is a test to run.
FROM ${BASE} AS libraries
COPY pom.xml /warmup/
COPY src /warmup/src
RUN mvn --batch-mode --no-transfer-progress --file /warmup/pom.xml \
    -Dmaven.repo.local=/opt/maven-libraries/repository clean verify

# Second stage: the Java image again, with only the downloads added.
FROM ${BASE}
COPY --from=libraries /opt/maven-libraries /opt/maven-libraries

# Maven reads MAVEN_ARGS on every start. "--offline" makes a missing library
# fail at once with its name, instead of after a slow network error. The
# "tail" is a second library folder that Maven only reads; what it writes
# still goes to the home folder, because this image is read-only when used.
ENV MAVEN_ARGS="--offline -Dmaven.repo.local.tail=/opt/maven-libraries/repository"
