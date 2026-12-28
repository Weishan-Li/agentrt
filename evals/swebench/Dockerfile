# The official SWE-bench harness. It writes scripts with the host's line endings,
# so it does not work when run directly on Windows.
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
# The harness removes its containers with the docker command.
COPY --from=docker:29-cli /usr/local/bin/docker /usr/local/bin/docker
RUN pip install --no-cache-dir swebench==5.0.2
WORKDIR /out
ENTRYPOINT ["python", "-m", "swebench.harness.run_evaluation"]
