# Container image of the dashboard + terminal tools (single node / demo / evaluation). NOT used for the real cluster: SLURM, munge and MPI must run
# on the cluster nodes themselves; inside the container the scheduler mode is 'local'. Build: docker build -f deploy/Dockerfile -t hpc-ai-advisor .
FROM ubuntu:24.04
ENV DEBIAN_FRONTEND=noninteractive PYTHONPATH=/app/src HPCADV_SCHEDULER=local
RUN apt-get update && apt-get install -y --no-install-recommends build-essential make python3 python3-venv python3-pip openmpi-bin libopenmpi-dev time sqlite3 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN python3 -m venv /app/.venv && /app/.venv/bin/pip install --no-cache-dir -r requirements.txt
COPY . .
RUN make build && useradd --create-home advisor && chown -R advisor /app
USER advisor
EXPOSE 5000
HEALTHCHECK CMD python3 -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:5000/api/health')" || exit 1
CMD ["/app/.venv/bin/python", "-m", "hpcadvisor.cli", "serve", "--host", "0.0.0.0"]
