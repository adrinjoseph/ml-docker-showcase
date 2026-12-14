# ml-docker-showcase

1. **Prerequisites:** install and start Docker Desktop; install `uv`.
2. **Open terminal:** open this folder in VS Code, press `Ctrl + ~`.
3. **Generate lockfile:**
   ```
   uv lock
   ```
4. **Build and start:**
   ```
   docker compose up --build
   ```
5. **Test:**
   - UI: http://localhost:8000
   - Swagger docs: http://localhost:8000/docs
