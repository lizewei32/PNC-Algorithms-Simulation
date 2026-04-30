FROM python:3.12-slim
WORKDIR /lizewei
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
EXPOSE 8000
CMD ["streamlit", "run", "web_app/app.py", "--server.port=8000", "--server.address=0.0.0.0"]