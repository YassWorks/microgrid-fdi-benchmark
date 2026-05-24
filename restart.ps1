docker compose down
Get-ChildItem .cache -Force | Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
docker compose up --build
