"""
检查系统配置是否正确
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env file
load_dotenv()

def check_config():
    """检查配置"""
    print("=" * 50)
    print("RAG系统配置检查")
    print("=" * 50)
    
    # Check configuration mode
    use_local_embedding = os.getenv("USE_LOCAL_EMBEDDING", "true").lower() == "true"
    use_local_rerank = os.getenv("USE_LOCAL_RERANK", "true").lower() == "true"
    use_local_llm = os.getenv("USE_LOCAL_LLM", "false").lower() == "true"
    
    print(f"📊 配置模式:")
    print(f"   Embedding: {'本地模型' if use_local_embedding else '在线API'}")
    print(f"   Rerank: {'本地模型' if use_local_rerank else '在线API'}")
    print(f"   LLM: {'本地模型' if use_local_llm else '在线API'}")
    
    # Check API Key (only needed if LLM uses online API)
    llm_provider = os.getenv("LLM_API_PROVIDER", "openai").lower().strip()
    print(f"   LLM提供商: {llm_provider}")
    
    api_key_set = False
    if not use_local_llm:
        if llm_provider == "openai":
            api_key = os.getenv("OPENAI_API_KEY", "").strip()
            if api_key and api_key != "sk-your-actual-api-key-here" and len(api_key) > 10:
                print("✅ OPENAI_API_KEY: 已设置")
                api_key_set = True
            else:
                print("❌ OPENAI_API_KEY: 未设置（LLM使用OpenAI需要）")
        elif llm_provider == "deepseek":
            api_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
            if api_key and api_key != "sk-your-actual-api-key-here" and len(api_key) > 10:
                print("✅ DEEPSEEK_API_KEY: 已设置")
                api_key_set = True
            else:
                print("❌ DEEPSEEK_API_KEY: 未设置（LLM使用DeepSeek需要）")
        elif llm_provider == "qwen":
            api_key = os.getenv("QWEN_API_KEY", "").strip()
            if api_key and api_key != "sk-your-actual-api-key-here" and len(api_key) > 10:
                print("✅ QWEN_API_KEY: 已设置")
                api_key_set = True
            else:
                print("❌ QWEN_API_KEY: 未设置（LLM使用Qwen需要）")
        else:
            print(f"⚠️  未知的LLM提供商: {llm_provider}")
            print(f"   支持的提供商: openai, deepseek, qwen")
    else:
        print("ℹ️  API密钥: 不需要（LLM使用本地模型）")
        api_key_set = True
    
    # Check API Base and models based on provider
    if llm_provider == "openai":
        api_base = os.getenv("OPENAI_API_BASE", "https://api.openai.com/v1")
        model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        print(f"📡 OpenAI API Base: {api_base}")
        print(f"💬 OpenAI模型: {model}")
    elif llm_provider == "deepseek":
        api_base = os.getenv("DEEPSEEK_API_BASE", "https://api.deepseek.com/v1")
        model = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
        print(f"📡 DeepSeek API Base: {api_base}")
        print(f"💬 DeepSeek模型: {model}")
    elif llm_provider == "qwen":
        api_base = os.getenv("QWEN_API_BASE", "https://dashscope.aliyuncs.com/compatible-mode/v1")
        model = os.getenv("QWEN_CHAT_MODEL", "qwen-turbo")
        print(f"📡 Qwen API Base: {api_base}")
        print(f"💬 Qwen模型: {model}")
    
    # Check embedding model
    if use_local_embedding:
        embed_model = os.getenv("LOCAL_EMBED_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
        print(f"🔤 Embedding模型（本地）: {embed_model}")
    else:
        embed_model = os.getenv("QWEN_EMBED_MODEL", "text-embedding-v2")
        print(f"🔤 Embedding模型（在线）: {embed_model}")
    
    # Check .env file
    env_file = Path(".env")
    if env_file.exists():
        print("✅ .env 文件存在")
    else:
        print("⚠️  .env 文件不存在")
        print("   可以复制 .env.example 为 .env 并填写配置")
    
    # Check directories
    from rag_config import DATA_PDF_DIR, DATA_MARKDOWN_DIR, DATA_IMAGES_DIR, INDEX_DIR
    dirs = [DATA_PDF_DIR, DATA_MARKDOWN_DIR, DATA_IMAGES_DIR, INDEX_DIR]
    for d in dirs:
        if d.exists():
            print(f"✅ 目录存在: {d}")
        else:
            print(f"⚠️  目录不存在: {d} (将自动创建)")
    
    print("=" * 50)
    
    # Final check
    if not use_local_llm:
        if not api_key_set:
            print("\n⚠️  警告: 请先配置API密钥才能使用系统")
            if llm_provider == "openai":
                print("\n配置步骤:")
                print("1. 访问 https://platform.openai.com/api-keys")
                print("2. 登录并获取 API Key")
                print("3. 在 .env 文件中设置:")
                print("   LLM_API_PROVIDER=openai")
                print("   OPENAI_API_KEY=sk-your-actual-key")
            elif llm_provider == "deepseek":
                print("\n配置步骤:")
                print("1. 访问 https://platform.deepseek.com/api_keys")
                print("2. 登录并获取 API Key")
                print("3. 在 .env 文件中设置:")
                print("   LLM_API_PROVIDER=deepseek")
                print("   DEEPSEEK_API_KEY=sk-your-actual-key")
            elif llm_provider == "qwen":
                print("\n配置步骤:")
                print("1. 访问 https://dashscope.console.aliyun.com/")
                print("2. 登录并获取 API Key")
                print("3. 在 .env 文件中设置:")
                print("   LLM_API_PROVIDER=qwen")
                print("   QWEN_API_KEY=sk-your-actual-key")
            else:
                print(f"\n请在 .env 文件中设置 LLM_API_PROVIDER 为: openai, deepseek 或 qwen")
        else:
            print("\n✅ 配置检查完成，系统可以正常使用")
    else:
        print("\n✅ 配置检查完成，系统可以正常使用（使用本地模型）")

if __name__ == "__main__":
    check_config()

