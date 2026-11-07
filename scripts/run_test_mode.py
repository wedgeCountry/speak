from app import DEFAULT_PORT

if __name__ == "__main__":
    # sudo ufw allow 6563
    import uvicorn

    uvicorn.run("app.main:app", host="127.0.0.1", port=DEFAULT_PORT)
