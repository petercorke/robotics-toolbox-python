# Robotics Toolbox for Python (ICRA 2021, "Not your grandmother's toolbox")
# Headless replication image: builds the nanobind C++ extensions from source
# and runs the paper's example script (examples/icra2021.py, minus the Swift
# browser visualiser) plus fkine/jacobian/IK timing and a pytest subset.
#
# Build:
#   docker build --progress=plain -t osrr/petercorke__robotics-toolbox-python:demo .
# Run demo (CPU only; prints "[demo] RESULT: PASS|FAIL"):
#   docker run --rm --name osrr_rtb -e NVIDIA_VISIBLE_DEVICES=void \
#       osrr/petercorke__robotics-toolbox-python:demo
# Run the full unit-test suite instead:
#   docker run --rm -e NVIDIA_VISIBLE_DEVICES=void \
#       osrr/petercorke__robotics-toolbox-python:demo \
#       pytest -q tests --ignore=tests/test_blocks.py -p no:cacheprovider
FROM python:3.12-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 MPLBACKEND=Agg \
    PYTHONDONTWRITEBYTECODE=1
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /rtb
COPY . /rtb

# rtb-data from the repo (meshes/URDFs), then the toolbox itself with the
# extras the paper uses (collision checking, QP) and the test deps.
RUN pip install ./rtb-data \
    && pip install ".[collision,qp,ik]" pytest pytest-timeout pyyaml \
    && cd / && python -c "import roboticstoolbox._fknm_c, roboticstoolbox._frne_c; print('compiled extensions OK')"

# Run as an unprivileged user (the toolbox is installed system-wide above).
RUN useradd --create-home --uid 1000 rtb
USER rtb

CMD ["bash", "/rtb/docker/run_demo.sh"]
