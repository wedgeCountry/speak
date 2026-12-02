from app import DEFAULT_HOST, DEFAULT_PORT

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host=DEFAULT_HOST, port=DEFAULT_PORT)
