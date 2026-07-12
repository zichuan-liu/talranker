RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        build-essential \
        ninja-build \
        nvidia-cuda-dev && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

RUN pip install --no-cache-dir --upgrade pip
RUN pip install --upgrade iris-ml-run

RUN pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121 

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
RUN pip install lxml readability-lxml bs4 markdown
RUN git clone --depth 1 https://github.com/microsoft/DeepSpeed.git && \
    DS_BUILD_FUSED_ADAM=1 pip install --no-cache-dir ./DeepSpeed && \
    rm -rf DeepSpeed

RUN pip install --no-cache-dir flash-attn==2.8.3 --no-build-isolation
RUN pip install --upgrade trl perplexityai

RUN pip install -U mteb==1.32.0 datasets huggingface_hub
RUN pip install -U datasets==4.8.4 