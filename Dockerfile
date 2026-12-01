FROM python:3.13-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY .streamlit/ .streamlit/
COPY app.py engine.py i18n.py ./
COPY data/ data/
EXPOSE 8080
CMD ["streamlit", "run", "app.py"]
