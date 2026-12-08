import os
from openai import OpenAI
from dotenv import load_dotenv

def get_client():
    # 只使用 DeepSeek 凭据，不把其他服务的密钥发过去。
    load_dotenv()
    api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        raise ValueError("未设置 DEEPSEEK_API_KEY")
    return OpenAI(
        api_key=api_key,
        base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
        timeout=60.0,
    )

def chat(client, model="deepseek-flash", stream=False, reasoning_effort="high", extra_body={"thinking": {"type": "enabled"}}, 
         system_prompt="You are a helpful assistant", user_prompt="Hello"):
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        stream=stream,
        reasoning_effort=reasoning_effort,
        extra_body=extra_body,
    )
    return response.choices[0].message.content


def chat_json(client, *, system_prompt, user_prompt, model=None):
    # 请求非流式 JSON，便于一次性验证完整计划。
    options = {}
    if client.base_url.host == 'api.deepseek.com':
        options['extra_body'] = {'thinking': {'type': 'disabled'}}
    response = client.with_options(max_retries=1).chat.completions.create(
        model=model or os.getenv("DEEPSEEK_MODEL") or "deepseek-flash",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        response_format={"type": "json_object"},
        max_tokens=1200,
        stream=False,
        **options,
    )

    # 截断和空响应不交给计划解析器。
    choice = response.choices[0]
    content = choice.message.content
    if choice.finish_reason != "stop" or not content or not content.strip():
        raise ValueError(f"DeepSeek 未返回完整 JSON：{choice.finish_reason}")
    return content

if __name__ == "__main__":
    client = get_client()
    print(chat(client))
