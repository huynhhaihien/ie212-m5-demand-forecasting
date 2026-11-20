# Phuong an du phong: khong dung quay.io, chi dung Docker Hub + pip
# Spark = PySpark 3.5.1 (khop Lab 3, Lab 4), Python 3.11
FROM python:3.11-slim-bookworm

RUN apt-get update \
 && apt-get install -y --no-install-recommends openjdk-17-jre-headless procps \
 && rm -rf /var/lib/apt/lists/*

ENV JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64

RUN pip install --no-cache-dir \
    pyspark==3.5.1 jupyterlab pandas pyarrow numpy

RUN mkdir -p /home/jovyan/project /data /work
WORKDIR /home/jovyan

EXPOSE 8888 4040
CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--allow-root", "--ServerApp.token=ie212", "--notebook-dir=/home/jovyan"]
