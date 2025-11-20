FROM pytorch/pytorch:1.12.1-cuda11.3-cudnn8-devel

WORKDIR /workspace

COPY . /workspace

RUN pip install --upgrade pip

RUN apt-get update && \
    apt-get install -y libgl1 libglib2.0-0 && \
    rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir -r requirements.txt

RUN chmod +x /workspace/predict.sh

ENTRYPOINT ["/workspace/predict.sh"]
