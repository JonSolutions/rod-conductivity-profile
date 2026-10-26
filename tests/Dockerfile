FROM python:3.12-slim-bookworm@sha256:392307d22300de8b5986851a12d9176dfc0fc073e65bf6523ebd7dcbeb23564e
ENV PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_DEFAULT_TIMEOUT=600 PIP_RETRIES=20
RUN pip install --no-cache-dir numpy==2.3.2 scipy==1.16.1 pytest==8.4.1
RUN mkdir -p /app /logs/verifier
COPY . /tests
RUN chmod -R u+rwX,go-rwx /tests && chmod 0700 /tests /logs/verifier && chmod 0755 /app
WORKDIR /tests
