FROM apache/airflow:2.10.5

COPY requirements.txt /tmp/requirements.txt

# Pin apache-airflow so pip cannot upgrade or downgrade Airflow itself while installing the ML packages
RUN pip install --no-cache-dir "apache-airflow==${AIRFLOW_VERSION}" -r /tmp/requirements.txt
