# Папка для весов CE-VAE

Сюда нужно положить **скачанный вручную** файл с весами модели, иначе
полноценный инференс работать не будет (смок-тест из `RunCheckerTest.py`
работает и без них).

## Что и куда положить

| Имя файла                         | Размер | Откуда скачать |
|-----------------------------------|--------|----------------|
| `imagenet-pre-trained-cevae.ckpt` | ~970 MB | [Google Drive (моя ссылка)][gdrive] |

[gdrive]: https://drive.google.com/drive/folders/1mA07gSyvtX21sb9s32RxDBVsISHpcYQ5?usp=sharing

После скачивания структура папки должна быть такой:

```
data/
├── README.md                          (этот файл)
└── imagenet-pre-trained-cevae.ckpt    (~970 MB, скачивается вручную)
```

## Альтернативные веса (необязательно)

Авторы статьи также раздают LSUI-обученный чекпойнт (даёт лучшее визуальное
качество на подводных снимках):
[SharePoint авторов][sharepoint-lsui].

[sharepoint-lsui]: https://uniudamce-my.sharepoint.com/:u:/g/personal/niki_martinel_uniud_it/ERyTb1QQvARBuU6GL_-M2egBlndUS6Xi0LLPxEP2AI8qxg?e=RMQMQu

## Почему файл не лежит в репозитории?

Чекпойнт весит ~1 GB — слишком много для git. Папка `data/` добавлена в
`.gitignore`, поэтому файл с весами **никогда не попадёт в коммит**, но
будет доступен внутри Docker-контейнера, если вы подмонтируете эту папку
(см. инструкции в корневом `README.md`).
