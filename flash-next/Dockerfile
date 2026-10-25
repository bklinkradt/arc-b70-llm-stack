# Strata's server and its SYCL engine in one container, so llama-swap's gpu-layout can
# start and stop it like the other models. Upstream runs the server on the host and the
# engine through `docker run` (sycl/serve/strata-sycl.sh); here the server starts the
# engine binary directly. The base is the image Strata's setup builds
# (`./setup.sh --backend sycl`, tag strata-sycl-dev): it holds the oneAPI runtime the
# AOT-built engine links against. Strata's code, engine and models are mounted, not copied.
FROM strata-sycl-dev
COPY requirements.txt /tmp/requirements.txt
RUN python3 -m pip install --no-cache-dir --break-system-packages -r /tmp/requirements.txt
