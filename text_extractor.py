def extract_text(response):
    if isinstance(response.content, str):
        return response.content

    return "\n".join(
        block["text"]
        for block in response.content
        if block.get("type") == "text"
    )