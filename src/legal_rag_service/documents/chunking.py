import re

def count_tokens(text, tokenizer):
    
    token_list = tokenizer.encode(text)
    return len(token_list)

def split_block(text, tokenizer, max_tokens=400):

    result = []
    current_words = []

    if count_tokens(text, tokenizer) <= max_tokens:
        return [text]

    words = text.split()

    for word in words:
        candidate = " ".join(current_words + [word])
        if count_tokens(candidate, tokenizer) <= max_tokens:
            current_words.append(word)
        else:
            result.append(" ".join(current_words))
            current_words = [word]

    result.append(" ".join(current_words))

    return result

def make_document_chunks(document, tokenizer, max_tokens=400):
    chunks = []
    blocks = document["blocks"]
    
    if document["kind"] == "legal_act":
        blocks = protect_lists(blocks, tokenizer, max_tokens)
    
    grouping_blocks = group_blocks(blocks, tokenizer, max_tokens, document["kind"])
    article_heading = None

    for block in grouping_blocks:
        first_string = block.split("\n", 1)[0]
        if document["kind"] == "legal_act" and first_string.startswith("Статья "):
            article_heading = first_string
        
        parts = split_block(block, tokenizer, max_tokens)

        for part in parts:
            chunks.append({
                "text": part,
                "source_id": document["id"],
                "title": document["title"],
                "article_heading": article_heading,
                "url": document["url"],
                "chunk_index": len(chunks)
            })
    
    return chunks

def starts_new_section(block):
    return (
        block.startswith("Статья ")
        or re.match(r"^\d+(?:\.\d+)*\.\s", block) is not None
    )


def protect_lists(blocks, tokenizer, max_tokens):
    result = []
    i = 0

    while i < len(blocks):
        if blocks[i].rstrip().endswith(("следующих случаев:", "следующих случаях:", "следующих условий:")):
            j = i + 1
            while j < len(blocks) and not starts_new_section(blocks[j]) and blocks[j].rstrip().endswith(";"):
                j += 1
            if i + 1 < j < len(blocks) and not starts_new_section(blocks[j]) and blocks[j].rstrip().endswith("."):
                candidate = "\n".join(blocks[i: j + 1])
                if count_tokens(candidate, tokenizer) <= max_tokens:
                    result.append(candidate)
                    i = j + 1
                    continue
        result.append(blocks[i])
        i += 1

    return result

        
def group_blocks(blocks, tokenizer, max_tokens, kind):

    result = []
    current = []

    for block in blocks:
        if block.startswith("Статья ") and len(current) != 0:
            result.append("\n".join(current))
            current = []
        
        starts_point = re.match(r"^\d+(?:\.\d+)*\.\s", block) is not None
        current_has_point = any(re.match(r"^\d+(?:\.\d+)*\.\s", item) is not None
            for item in current)
        
        if kind == "legal_act" and starts_point and current_has_point:
            result.append("\n".join(current))
            current = []
        
        candidate = "\n".join(current + [block])
        
        if count_tokens(candidate, tokenizer) <= max_tokens:
            current.append(block)
        else:
            if len(current) != 0:
                result.append("\n".join(current))
            current = [block]

    if len(current) != 0:
        result.append("\n".join(current))
    
    return result