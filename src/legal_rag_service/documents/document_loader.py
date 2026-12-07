from pathlib import Path 
from docx import Document
from bs4 import BeautifulSoup
from docx.table import Table
from docx.text.paragraph import Paragraph

def extract_docx_paragraphs(path: Path) -> list[str]:
    document = Document(path)

    text_list = []

    for item in document.iter_inner_content():
        
        if isinstance(item, Paragraph):
            clean_text = item.text.strip()
            if clean_text:
                text_list.append(clean_text)
        
        elif isinstance(item, Table):
            for row in item.rows:
                for cell in row.cells:
                    clean_text = cell.text.strip()
                    if clean_text:
                        text_list.append(clean_text)

    correct_text_list = []

    for block in text_list:
        if block.startswith("Документ предоставлен КонсультантПлюс") or block.startswith("Список изменяющих документов"):
            continue
        else:
            correct_text_list.append(block)
    
    return correct_text_list

def extract_guidance_html_blocks(path: Path) -> list[str]:
    html = path.read_text(encoding="utf-8")
    soup = BeautifulSoup(html, "html.parser")
    body = soup.select_one(".content-one .content")
    if not body:
        raise ValueError
    
    text_list = []

    for tag in body.find_all(["p", "h4"], recursive=True):
        clean_text = tag.get_text(" ", strip=True)
        if clean_text:
            text_list.append(clean_text)

    return text_list
    

def extract_act_html_blocks(path: Path) -> list[str]:
    html = path.read_text(encoding="utf-8")
    soup = BeautifulSoup(html, "html.parser")
    body = soup.select_one(".content__main .wysiwyg__wrapper")
    if body is None:
        raise ValueError

    text_list = []

    for paragraph in body.find_all("p"):
        clean_text = paragraph.get_text(" ", strip=True)
        if clean_text and not clean_text.startswith("Последнее обновление:"):
            text_list.append(clean_text)

    return text_list
