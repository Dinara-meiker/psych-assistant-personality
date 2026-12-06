"""Загрузка оригинального текста Джеймса из Project Gutenberg."""
import re
from pathlib import Path
import requests


def main():
    folder = Path(__file__).resolve().parent / 'data' / 'documents'
    folder.mkdir(exist_ok=True)
    url = 'https://www.gutenberg.org/cache/epub/55262/pg55262.txt'
    response = requests.get(url, timeout=90)
    response.raise_for_status()
    text = response.content.decode('utf-8-sig')
    body = re.split(r'\*\*\* START OF THE PROJECT GUTENBERG EBOOK[^\n]*\*\*\*', text, maxsplit=1, flags=re.I)[-1]
    body = re.split(r'\*\*\* END OF THE PROJECT GUTENBERG EBOOK', body, maxsplit=1, flags=re.I)[0]
    headings = list(re.finditer(r'(?im)^\s*CHAPTER\s+[IVXLCDM]+\.\s*\n(?:\s*\n)*\s*([^\n]+)', body))
    candidates = [(i,m) for i,m in enumerate(headings) if 'SELF' in m.group(1).upper()]
    if not candidates:
        raise RuntimeError('Не найдена глава о Я; проверьте оригинал по ссылке в README')
    i,m = candidates[-1]
    chapter = body[m.start():headings[i+1].start() if i+1<len(headings) else len(body)].strip()
    if len(chapter)<5000 or len(chapter)>150000:
        raise RuntimeError('Неожиданный размер главы; проверьте оригинал')
    (folder / 'james_self.txt').write_text('William James. Psychology: Briefer Course (1892). '+url+'\n\n'+chapter, encoding='utf-8')
    print('Источник Джеймса сохранён')


if __name__ == '__main__':
    main()
