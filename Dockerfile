FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends ngspice && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
# Run as an unprivileged user: even if something slips past the netlist filter, it can't touch much.
RUN useradd -m eelab
USER eelab
ENV HOST=0.0.0.0 PORT=8000
EXPOSE 8000
CMD ["python", "server.py", "--transport", "http"]
