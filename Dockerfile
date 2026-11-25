# PySpark 3.5.1, Python 3.11; Java 17 is required by Spark.
FROM python:3.11-slim-bookworm@sha256:a83ba18aef0f865b1a4a611c2cf460fe446f2795673bbb9fe43be570439e3b39

RUN apt-get update \
 && apt-get install -y --no-install-recommends openjdk-17-jre-headless procps \
 && rm -rf /var/lib/apt/lists/*

ENV JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64

COPY requirements.txt requirements.lock.txt /tmp/
RUN pip install --no-cache-dir "pip==26.3" \
 && pip install --no-cache-dir --retries 10 --resume-retries 10 \
    -r /tmp/requirements.txt -r /tmp/requirements.lock.txt \
 && pip check

RUN mkdir -p /home/jovyan/project /data /work
WORKDIR /home/jovyan

EXPOSE 8888 4040
CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--allow-root", "--ServerApp.token=ie212", "--notebook-dir=/home/jovyan"]
