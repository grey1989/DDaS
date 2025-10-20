import h5py
import csv
import pandas as pd
from PIL import Image

csvfile_path = '../data/fashiongen_train'

headline = ['index','description']

file_h5 = h5py.File('../../../Public_Dataset/FashionGen/fashiongen_256_256_train.h5', 'r')
csvfile = open(csvfile_path + '.csv', 'w', newline='')
writer = csv.DictWriter(csvfile, fieldnames=headline)
writer.writeheader()
for i in range(0,len(file_h5['index'])-1):

    index = file_h5['index'][i][0]
    print(i)
    try:
        description = str(file_h5['input_description'][i][0],'UTF-8')
        description = description.replace('\n', '').replace('\r', '')
    except Exception as e:
        continue
    # img = Image.fromarray(file_h5['input_image'][i])
    # img.save('../data/images_train/' + str(index) + '.jpg')
    newData = {'index': str(index), 'description': description}
    writer.writerow(newData)

csvfile.close()
df = pd.read_csv("../data/fashiongen_train.csv")
# df.drop(df.index[[0]],inplace=True)
df.to_csv("../data/fashiongen_train.csv",header=None,index=False,encoding="utf-8")
