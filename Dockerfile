FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016 AS base
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1
COPY requirements.txt requirements-docker.txt ./
RUN python -m pip install --no-cache-dir -r requirements.txt -c requirements-docker.txt

FROM base AS source
COPY adaptive/__init__.py adaptive/assets.py adaptive/download.py adaptive/
COPY configs/kitti.yaml configs/
RUN python -m adaptive.download source

FROM base AS cpu
COPY adaptive adaptive
COPY tests tests
COPY configs configs
COPY examples/kitti examples/kitti
COPY reports/pose_second/trajectory.csv reports/pose_second/trajectory.csv
RUN python -m unittest discover -s tests
CMD ["python", "-m", "adaptive.run"]

FROM pytorch/pytorch:2.9.1-cuda12.8-cudnn9-runtime@sha256:7b324d212a4450795b49edba9949b7cdc72429148a64e974334bfe5774d51385 AS gpu
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HOME=/tmp HF_HOME=/tmp/hf \
    OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
COPY requirements*.txt ./
RUN python -m pip install --no-cache-dir -r requirements-gpu.txt -c requirements-docker.txt && python -m pip check
COPY --from=source /app/vendor/ /app/vendor/
COPY --from=cpu /app/ /app/
RUN python -m unittest discover -s tests
CMD ["python", "-m", "adaptive.run", "--rgb"]
