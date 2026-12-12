# The image `loopsmith --sandbox --sandbox-image java` runs commands in
# (decision 85): Java 21 (Eclipse Temurin) with Maven 3.9, for Java projects
# such as phase 5's Spring Boot tasks. loopsmith builds it from this file the
# first time it is needed, and its tag carries a fingerprint of this file
# (decision 67).
#
# The sandbox has no network, so a project's own dependencies come from
# Maven Central during --setup, which has it (decision 82).

FROM maven:3.9-eclipse-temurin-21

# git, so commands can read the project's history.
RUN apt-get update \
 && apt-get install -y --no-install-recommends git \
 && rm -rf /var/lib/apt/lists/*

# Maven keeps what it downloads under $HOME/.m2: with --setup that is the
# run's home volume, so the downloads are still there for the agent
# (decision 83). Java itself ignores HOME and takes the home folder from the
# system: /root here, read-only in the sandbox, or none at all for a user
# the image does not know, as on Linux. Maven reads ${env.HOME} each time
# it runs. The single quotes keep the shell from touching it at build time.
RUN printf '%s\n' \
    '<settings>' \
    '  <localRepository>${env.HOME}/.m2/repository</localRepository>' \
    '</settings>' \
    > /usr/share/maven/conf/settings.xml

# The base image sets MAVEN_CONFIG=/root/.m2, and a project's own Maven
# wrapper (./mvnw) passes that value to Maven as an argument, which fails
# ("Unknown lifecycle phase"). Its start-up script copies files into
# /root/.m2, which the read-only sandbox refuses. Neither is wanted here.
ENV MAVEN_CONFIG=
ENTRYPOINT []
