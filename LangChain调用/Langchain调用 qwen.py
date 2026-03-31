import os
from pathlib import Path
from sys import prefix

import dashscope
from dotenv import load_dotenv
from langchain_community.llms.tongyi import Tongyi
from langchain_core.prompts import PromptTemplate, FewShotPromptTemplate

env_path = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(dotenv_path=env_path)
dashscope_api = os.getenv("DASHSCOPE_API_KEY")
dashscope.base_http_api_url = "https://dashscope-intl.aliyuncs.com/api/v1"
dashscope.api_key=dashscope_api
model = Tongyi(model="qwen-max", dashscope_api_key=dashscope_api)



# res = model.invoke(input="你可以做什么？")
# invoke 就是一次性把回答都给你 而 stream 的话是流式回答
# 所以 stream 的res 其实是一个迭代器不可以直接 print 但是 invoke 的可以
# res = model.stream(input="你可以做什么？")
#
# for chunk in res:
#     print(chunk, end="", flush=True)
#


# 这种直接用 promptTemplate 的是 zero shot 的方式，即不用给实例直接问
# prompt_templete = PromptTemplate.from_template("可以根据我提供的姓氏和性别生成一个中文名字吗，姓氏：{lastname}，性别：{gender}")
#
# chain = prompt_templete | model
#
# res = chain.invoke(
#     input={
#         "lastname":"陆",
#         "gender":"女"
#     }
# )
#
# print(res)


# 下面是 few shot 的方式，即需要提供一些实例，用的是 fewshotTemplate
# FewShotPromptTemplate(
#           example_prompt=None,    示例数据的模板
#           examples=None,          示例的数据（用来注入动态数据的），list内套字典
#           prefix=None,            示例之前的提示问
#           suffix=None,            示例之后的提示词
#           input_variables= []     声明在前缀或后缀中所需要注入的变量名
prompt_temp = PromptTemplate.from_template("单词：{word}, 反义词：{antonym}")
examples_data = [
    {"word": "大","antonym": "小"},
    {"word": "左","antonym": "右"}
]

few_shot_temp = FewShotPromptTemplate(
    example_prompt=prompt_temp,
    examples=examples_data,
    prefix="请告知我单词的反义词是什么，下面是具体的例子：",
    suffix="根据上面的例子告诉我{input_word}的反义词是什么？",
    input_variables=["input_word"]
)

res = model.invoke(input=few_shot_temp.invoke(input={"input_word":"前"}).to_string())
print(res)