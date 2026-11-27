

if __name__ == "__main__":
    import app
    import uvicorn
    from app.config import get_settings

    settings = get_settings()

    uvicorn.run("app.main:app",
                host=app.DEFAULT_HOST,
                port=app.DEFAULT_PORT,
                log_level=settings.log_level,
                )