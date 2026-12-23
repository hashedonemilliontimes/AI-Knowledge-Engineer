# NAGA Rulebook Assistant UI

## Run locally

In terminal 1, start Chroma and the FastAPI backend:

```bash
cd /Users/gavinmilligan/Documents/AI-Knowledge-Engineer
chroma run --path app/DB --port 8001
```

In terminal 2:

```bash
cd /Users/gavinmilligan/Documents/AI-Knowledge-Engineer
uvicorn app.main:app --reload --port 8000
```

In terminal 3:

```bash
cd /Users/gavinmilligan/Documents/AI-Knowledge-Engineer/app/frontend
npm install
npm run dev
```

Open <http://127.0.0.1:5173>.

The Vite proxy sends `/api/*` requests to FastAPI at `http://127.0.0.1:8000`.

## Docker / Umbrel

From the repository root, copy `.env.example` to `.env`, set `ANTHROPIC_API_KEY`, then run:

```bash
docker compose up --build -d
```

Open `http://<LINUX-MACHINE-IP>:5173`. See the root README for first-time Chroma indexing,
logs, and stop commands.
