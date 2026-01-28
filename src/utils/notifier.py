import requests
from loguru import logger

def send_wechat(token, title, content):
    """
    发送微信推送 (基于 PushPlus)
    :param token: PushPlus 的 Token
    :param title: 消息标题
    :param content: 消息内容 (支持 HTML/Markdown)
    """
    if not token:
        logger.warning("未配置 PushPlus Token，跳过发送。")
        return

    url = "http://www.pushplus.plus/send"
    data = {
        "token": token,
        "title": title,
        "content": content,
        "template": "html" # 使用 html 格式，显示更好看
    }
    
    try:
        response = requests.post(url, json=data)
        res_json = response.json()
        if res_json.get("code") == 200:
            logger.success("✅ 微信推送成功！")
        else:
            logger.error(f"❌ 推送失败: {res_json.get('msg')}")
    except Exception as e:
        logger.error(f"❌ 推送网络错误: {e}")

if __name__ == "__main__":
    # 测试一下 (替换为你自己的 Token)
    TEST_TOKEN = "b85cb08f085e4508ad01c73d24274711" 
    send_wechat(TEST_TOKEN, "量化系统测试", "你好！这是来自 Python 的交易提醒。")