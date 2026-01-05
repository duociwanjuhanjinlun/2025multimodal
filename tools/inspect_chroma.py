import chromadb
from chromadb.config import Settings
import sys

def main():
    try:
        client = chromadb.Client(settings=Settings(chroma_db_impl='duckdb+parquet', persist_directory='chroma_db'))
    except Exception:
        client = chromadb.Client()
    print('Client type:', type(client))
    # Try list_collections
    try:
        cols = client.list_collections()
        print('list_collections:', cols)
    except Exception as e:
        print('list_collections failed:', e)

    for name in ['images','papers']:
        col = None
        try:
            col = client.get_collection(name)
        except Exception:
            try:
                col = client.get_or_create_collection(name=name)
            except Exception:
                col = None
        print(f'Collection {name}:', type(col))
        if col is not None:
            try:
                # try to get all ids
                res = col.get()
                print('  keys:', list(res.keys()))
                # print number of ids
                ids = res.get('ids')
                if ids is not None:
                    print('  count ids:', len(ids))
                else:
                    print('  no ids field')
            except Exception as e:
                print('  get() failed:', e)

if __name__ == "__main__":
    main()
