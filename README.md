# Noobackend

Noobackend is a FastAPI-based backend framework designed for visual inspection of WFSS data. It heavily depends on [jwstnoobfriend](https://github.com/yorhazero/jwstnoobfriend) and provides apis for [noobrowser](https://github.com/yorhazero/noobrowser) to visualize the data.

## How to start

**Note**: Noobackend is still in early development, and the API may change without notice. 

- As a FASTAPI-based backend, there is an auto-generated API documentation available at `http://localhost:your_port/docs` after you start the server. You can refer to it for the latest API details.

- You need to fill in the `.env` file with the required environment variables. A standard `.env` file should look like this:

```env
CLEAR_BOX_PATH="./assets/clear_box.json"
CLEAR_PRODUCTS_STAGE="3a"
GRISM_BOX_PATH="./assets/grism_box.json"
GRISM_PRODUCTS_STAGE="2b"

CATALOG_DB_URL="sqlite:///assets/catalog.db"
CACHE_DB_URL="sqlite:///static/cache.db"
TEMP_DIR="./static/temp/"
ASSETS_DIR="./assets/"

MAX_WORKERS=2
TEMP_CLEANUP_INTERVAL_MINUTES=60
```
Where the CLEAR_BOX_PATH and GRISM_BOX_PATH point to the JSON files containing the `jwstnoobfriend.navigation.FileBox` data for CLEAR and GRISM products, respectively. 

- After filling in the `.env` file, you can start the server as shown in [fastapi documentation](https://fastapi.tiangolo.com/tutorial/first-steps/#run-the-server):

```bash
uv run fastapi dev --host 0.0.0.0 --port 8848
```