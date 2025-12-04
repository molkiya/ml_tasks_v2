import pandas as pd

chunk_size = 25000000
# Название большого файла подставь
chunk_iter = pd.read_csv('../data/csv.csv', chunksize=chunk_size)

for chunk in chunk_iter:
    # Вот так будет называться файл
    output_file_name = f'bitcoin_network_{chunk_size}_rows.csv'
    chunk.to_csv(output_file_name, index=False)
    break