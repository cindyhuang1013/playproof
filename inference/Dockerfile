# Build context is the project root (see docker-compose.yml), so the shared
# feature module in dags/ can be copied in next to main.py.

# Stage 1: Builder stage
FROM python:3.10.16-slim-bookworm AS builder

RUN apt-get update && \
    apt-get install -y --no-install-recommends wget ca-certificates && \
    apt-get clean && rm -rf /var/lib/apt/lists/*

ENV SPARK_VERSION=3.5.4
ENV HADOOP_VERSION=3
ENV SPARK_FILENAME="spark-${SPARK_VERSION}-bin-hadoop${HADOOP_VERSION}.tgz"
ENV SPARK_URL_PRIMARY="https://dlcdn.apache.org/spark/spark-${SPARK_VERSION}/${SPARK_FILENAME}"
ENV SPARK_URL_BACKUP="https://archive.apache.org/dist/spark/spark-${SPARK_VERSION}/${SPARK_FILENAME}"

# Download Spark (primary mirror, then the archive)
RUN wget -q --retry-connrefused --waitretry=5 --tries=3 ${SPARK_URL_PRIMARY} -O ${SPARK_FILENAME} || \
    wget -q --retry-connrefused --waitretry=5 --tries=3 ${SPARK_URL_BACKUP} -O ${SPARK_FILENAME} || \
    (echo "Failed to download Spark from all sources!" && exit 1)
RUN tar xzf ${SPARK_FILENAME} -C /tmp && rm ${SPARK_FILENAME} && \
    mv /tmp/spark-${SPARK_VERSION}-bin-hadoop${HADOOP_VERSION} /spark

# Kafka connector + client JARs (versions must match Spark 3.5.x / Scala 2.12)
RUN wget -q -O /spark/jars/spark-sql-kafka-0-10_2.12-${SPARK_VERSION}.jar \
      https://repo1.maven.org/maven2/org/apache/spark/spark-sql-kafka-0-10_2.12/${SPARK_VERSION}/spark-sql-kafka-0-10_2.12-${SPARK_VERSION}.jar && \
    wget -q -O /spark/jars/spark-token-provider-kafka-0-10_2.12-${SPARK_VERSION}.jar \
      https://repo1.maven.org/maven2/org/apache/spark/spark-token-provider-kafka-0-10_2.12/${SPARK_VERSION}/spark-token-provider-kafka-0-10_2.12-${SPARK_VERSION}.jar && \
    wget -q -O /spark/jars/kafka-clients-3.4.1.jar \
      https://repo1.maven.org/maven2/org/apache/kafka/kafka-clients/3.4.1/kafka-clients-3.4.1.jar && \
    wget -q -O /spark/jars/commons-pool2-2.11.1.jar \
      https://repo1.maven.org/maven2/org/apache/commons/commons-pool2/2.11.1/commons-pool2-2.11.1.jar

# Python dependencies in a virtualenv
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
COPY inference/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt


# Stage 2: Runtime stage
FROM python:3.10.16-slim-bookworm AS runtime

RUN apt-get update && \
    apt-get install -y --no-install-recommends openjdk-17-jre-headless procps ca-certificates && \
    apt-get clean && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY --from=builder /spark /spark
COPY --from=builder /opt/venv /opt/venv
COPY inference/main.py /app/main.py
COPY dags/playproof_features.py /app/playproof_features.py

# Each ENV line can only use variables defined on earlier lines.
ENV SPARK_HOME=/spark
ENV PATH="/spark/bin:/opt/venv/bin:$PATH" \
    PYTHONPATH="/spark/python:/spark/python/lib/py4j-0.10.9.7-src.zip:/app" \
    PYSPARK_PYTHON=/opt/venv/bin/python \
    PYSPARK_DRIVER_PYTHON=/opt/venv/bin/python \
    SPARK_DRIVER_MEMORY=1g \
    PYTHONUNBUFFERED=1

# Quieter Spark logs
RUN cp /spark/conf/log4j2.properties.template /spark/conf/log4j2.properties && \
    sed -i 's/rootLogger.level = info/rootLogger.level = warn/' /spark/conf/log4j2.properties

RUN useradd -m sparkuser && mkdir -p /data && chown -R sparkuser:sparkuser /app /spark /data
USER sparkuser

CMD ["spark-submit", \
     "--conf", "spark.sql.shuffle.partitions=2", \
     "/app/main.py"]
