import uvicorn


def main() -> None:
    uvicorn.run("nl2pettachainer.api:create_default_app", factory=True, host="0.0.0.0", port=8080)


if __name__ == "__main__":
    main()
