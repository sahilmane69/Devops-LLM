FROM python:3.11-slim

WORKDIR /app

RUN pip install --no-cache-dir torch \
    --index-url https://download.pytorch.org/whl/cpu

RUN pip install --no-cache-dir \
    transformers==4.51.3 \
    peft==0.15.2 \
    accelerate==1.6.0 \
    datasets==3.5.0 \
    fastapi \
    uvicorn

COPY . .

EXPOSE 7860

CMD ["python", "-m", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]