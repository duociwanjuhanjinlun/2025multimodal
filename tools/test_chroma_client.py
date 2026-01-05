import chromadb
from chromadb.config import Settings
def main():
    try:
        c = chromadb.Client(settings=Settings(chroma_db_impl='duckdb+parquet', persist_directory='chroma_db'))
        print('created with settings OK')
    except Exception as e:
        print('settings client failed:', type(e), e)
        try:
            c2 = chromadb.Client()
            print('fallback client type', type(c2))
        except Exception as e2:
            print('fallback failed', e2)

if __name__ == '__main__':
    main()
