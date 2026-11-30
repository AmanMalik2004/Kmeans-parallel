# One emulated cluster node: Ubuntu + Open MPI + SSH + the compiled project.
# Build context is the repository root. From the repo root: docker build -f cluster/Dockerfile -t kmeans-node .
FROM ubuntu:24.04
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential openmpi-bin libopenmpi-dev openssh-server openssh-client \
        iproute2 iputils-ping ca-certificates procps time \
    && rm -rf /var/lib/apt/lists/* && mkdir -p /run/sshd
RUN useradd -m -s /bin/bash mpi
USER mpi
RUN mkdir -p /home/mpi/.ssh && ssh-keygen -q -t ed25519 -N "" -f /home/mpi/.ssh/id_ed25519 \
    && cp /home/mpi/.ssh/id_ed25519.pub /home/mpi/.ssh/authorized_keys \
    && printf "Host *\n  StrictHostKeyChecking no\n  UserKnownHostsFile /dev/null\n  LogLevel ERROR\n" > /home/mpi/.ssh/config \
    && chmod 700 /home/mpi/.ssh && chmod 600 /home/mpi/.ssh/config /home/mpi/.ssh/authorized_keys
COPY --chown=mpi:mpi Makefile /home/mpi/kmeans-parallel/Makefile
COPY --chown=mpi:mpi src /home/mpi/kmeans-parallel/src
COPY --chown=mpi:mpi scripts /home/mpi/kmeans-parallel/scripts
WORKDIR /home/mpi/kmeans-parallel
RUN sed -i 's/\r$//' scripts/*.sh Makefile && make && mkdir -p data results
USER root
CMD ["/usr/sbin/sshd", "-D"]
