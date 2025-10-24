import vertexai
from vertexai.generative_models import GenerativeModel, GenerationConfig, Tool
import json
import csv
import os
from googleapiclient.discovery import build

# --- 0. 定义concise_search搜索工具函数 ---
def concise_search(query: str, max_num_results: int = 3) -> str:
    """
    执行Google搜索并返回简洁、格式化的结果字符串。
    Args:
        query: 要搜索的查询字符串。
        max_num_results: 要返回的最大结果数量。
    Returns:
        一个包含搜索结果摘要的字符串，如果出错则返回错误信息。
    """
    print(f"--- 正在执行搜索工具: '{query}' ---")
    try:
        api_key = os.environ.get("GOOGLE_SEARCH_API_KEY")
        search_engine_id = os.environ.get("GOOGLE_SEARCH_CX")
        if not api_key or not search_engine_id:
            return "错误：搜索引擎的API Key或CX未在环境变量中设置。"
        
        service = build("customsearch", "v1", developerKey=api_key)
        res = service.cse().list(q=query, cx=search_engine_id, num=max_num_results).execute()

        if 'items' not in res:
            return "未找到相关结果。"
        
        formatted_results = []
        for i, item in enumerate(res['items']):
            result = (
                f"搜索结果 {i+1}:\n"
                f"  标题: {item.get('title', 'N/A')}\n"
                f"  链接: {item.get('link', 'N/A')}\n"
                f"  摘要: {item.get('snippet', 'N/A').replace(chr(10), ' ')}\n"
            )
            formatted_results.append(result)
        return "\n".join(formatted_results)
    except Exception as e:
        return f"搜索时发生错误: {e}"

# --- 1. 项目配置 ---
PROJECT_ID = "neap-openinghours"  
LOCATION = "us-central1"      

def get_poi_operating_hours(poi_list: list[str]) -> list:
    """
    通过 Vertex AI 调用 Gemini 模型和搜索工具，推断POI的典型营业时间。
    """
    vertexai.init(project=PROJECT_ID, location=LOCATION)

    # --- 2. 声明工具 ---
    from vertexai.generative_models import FunctionDeclaration

    concise_search_declaration = FunctionDeclaration(
        name="concise_search",
        description="Executes a Google search and returns a concise, formatted string of results. This tool MUST be used to find typical operating hours or closing days for a POI category in Hong Kong.",
        parameters={
            "type": "OBJECT",
            "properties": {
                "query": {"type": "STRING", "description": "The search query string to execute, e.g., 'typical opening hours for Water Sports Centre in Hong Kong'"},
                "max_num_results": {"type": "INTEGER", "description": "The maximum number of results to return. Defaults to 3 if not specified."}
            },
           "required": ["query"]
        },
    )
    search_tool_list = [Tool(function_declarations=[concise_search_declaration])]

    # --- 3. 定义模型的生成配置 ---
    generation_config = GenerationConfig(temperature=0,)

    # --- 4. 初始化 Gemini 模型 ---
    model = GenerativeModel("gemini-2.5-pro", tools=search_tool_list, generation_config=generation_config)

    # --- 5. 完整的 Prompt ---
    prompt_template = """
    ## ROLE
    You are a highly specialized AI data annotation agent. Your sole function is to process Point of Interest (POI) data by using the provided search tools to find their typical operating hours in Hong Kong. You do not rely on pre-existing knowledge.
    ## PRIMARY DIRECTIVE: TOOL-FIRST PROTOCOL
    For every single POI subcategory you are asked to process, you MUST use the concise_search tool to find its typical operating hours and common closing days in Hong Kong. Do not, under any circumstances, use your internal or pre-trained knowledge to answer. Your response must be directly informed by the search results.
    ## MANDATORY WORKFLOW
    1. For each POI in the task list, formulate a specific search query like “香港 [POI 小类] 一般营业时间” or "typical opening hours for [POI Sub Category] in Hong Kong".
    2. Execute the concise_search tool with the query.
    3. Analyze the search results. Carefully review the search output to determine the general operating schedule, paying close attention to any mention of specific closing days (e.g., Wednesdays).
    4. Once you have sufficient information, populate the JSON object for that POI based exclusively on the search information.
    5. Repeat for all POIs.
    ## CONTEXT & CONSTRAINTS
    1. Information Source: Your output must be 100% derived from the concise_search tool results.If the search tool does not provide enough information, you should reflect that uncertainty rather than guessing.
    2. Location: All searches and judgments must be specific to Hong Kong.
    3. Synthesizing Results: If search results provide slightly different hours for various businesses within the same category, determine the most common or representative schedule.
    4. Time Slot Definitions:
        'Daytime': Refers to the period from 6:00 AM to 7:00 PM.
        'Nighttime': Refers to the period from 7:00 PM to 6:00 AM the next day.
    5. Boolean Logic:
        'true': The POI category is typically open for business during any part of this time slot.
        'false': The POI category is typically closed for the entire duration of this time slot.

    ## OUTPUT FORMAT
    You MUST provide the output as a single JSON array (a list of JSON objects). 
    - The keys of the object should be the POI subcategory names provided in the input.
    - The value for each key should be another JSON object containing exactly 14 key-value pairs, corresponding to the 14 time slots.
    - The time slot keys must be: 'Monday_Daytime', 'Monday_Nighttime', 'Tuesday_Daytime', 'Tuesday_Nighttime', 'Wednesday_Daytime', 'Wednesday_Nighttime', 'Thursday_Daytime', 'Thursday_Nighttime', 'Friday_Daytime', 'Friday_Nighttime', 'Saturday_Daytime', 'Saturday_Nighttime', 'Sunday_Daytime', 'Sunday_Nighttime'.
    - The values must be boolean ('true' or 'false').
    - Do not include any explanations or text outside of the JSON object in your response.

    ## EXAMPLES
    Here is an example of the expected input and output:
    Example Input:
    ["468 080505 体育休闲服务 休闲场所 水上活动中心 Sports & Recreation Recreation Place Water Sports Centre", 
    "320 060415 购物服务 超级市场 万宁超市 Shopping Supermarket Mannings", 
    "400 070610 生活服务 电讯营业厅 中国移动香港 Daily Life Service Telecom Office China Mobile Hong Kong"]
    Example Output:
    ```json
    {
    "Type": "080505",
    "大类": "体育休闲服务",
    "中类": "休闲场所",
    "小类": "水上活动中心",
    "Big Category": "Sports & Recreation",
    "Mid Category": "Recreation Place",
    "Sub Category": "Water Sports Centre",
    "Operating_Status_HK": {
      "Monday_Daytime": true,
      "Monday_Nighttime": false,
      "Tuesday_Daytime": true,
      "Tuesday_Nighttime": false,
      "Wednesday_Daytime": false,
      "Wednesday_Nighttime": false,
      "Thursday_Daytime": true,
      "Thursday_Nighttime": false,
      "Friday_Daytime": true,
      "Friday_Nighttime": false,
      "Saturday_Daytime": true,
      "Saturday_Nighttime": false,
      "Sunday_Daytime": true,
      "Sunday_Nighttime": false
        }
    },
    {
    'Type':'060415',
    '大类':'购物服务',
    '中类':'超级市场',
    '小类':'万宁超市',
    'Big Category':'Shopping',
    'Mid Category':'Supermarket',
    'Sub Category':'Mannings',
    "Operating_Status_HK": {
        "Monday_Daytime": true,
        "Monday_Nighttime": true,
        "Tuesday_Daytime": true,
        "Tuesday_Nighttime": true,
        "Wednesday_Daytime": true,
        "Wednesday_Nighttime": true,
        "Thursday_Daytime": true,
        "Thursday_Nighttime": true,
        "Friday_Daytime": true,
        "Friday_Nighttime": true,
        "Saturday_Daytime": true,
        "Saturday_Nighttime": true,
        "Sunday_Daytime": true,
        "Sunday_Nighttime": true
        }
    },
    {
    'Type':'070610',
    '大类':'生活服务',
    '中类':'电讯营业厅',
    '小类':'中国移动香港',
    'Big Category':'Daily Life Service',
    'Mid Category':'Telecom Office',
    'Sub Category':'China Mobile Hong Kong',
    "Operating_Status_HK": {
        "Monday_Daytime": true,
        "Monday_Nighttime": true,
        "Tuesday_Daytime": true,
        "Tuesday_Nighttime": true,
        "Wednesday_Daytime": true,
        "Wednesday_Nighttime": true,
        "Thursday_Daytime": true,
        "Thursday_Nighttime": true,
        "Friday_Daytime": true,
        "Friday_Nighttime": true,
        "Saturday_Daytime": true,
        "Saturday_Nighttime": true,
        "Sunday_Daytime": true,
        "Sunday_Nighttime": true
        }
    },

    # THE TASK
    Now, generate the temporal data for the following list of POI sub-categories:
    """
    full_prompt = f"{prompt_template}\n{str(poi_list)}"
    
    print("--- 正在向 Vertex AI API 发送请求 (第一步)... ---")
    try:
        chat = model.start_chat()
        response = chat.send_message(full_prompt)
        
        while response.candidates[0].content.parts[0].function_call:
            function_call = response.candidates[0].content.parts[0].function_call
            
            if function_call.name == "concise_search":
                print(f"--- 模型请求调用工具: {function_call.name} ---")
                
                args = {key: value for key, value in function_call.args.items()}
                tool_result = concise_search(**args)
                
                print("--- 正在将工具结果返回给模型 (下一步)... ---")
                response = chat.send_message(
                    f"Tool execution result: {tool_result}",
                )
            else:
                print(f"错误：模型尝试调用一个未知的工具: {function_call.name}")
                return []
        
        print("--- 模型已完成工具调用, 正在生成最终答案... ---")
        cleaned_text = response.text.strip().replace("```json", "").replace("```", "").strip()
        result_data = json.loads(cleaned_text)
        return result_data

    except Exception as e:
        print(f"处理过程中发生错误: {e}")
        if 'response' in locals():
            print("--- 发生错误时的最终响应对象 ---")
            print(response)
        return []


# ==============================================================================
# --- 主程序入口 ---
# ==============================================================================
if __name__ == "__main__":
    if "GOOGLE_SEARCH_API_KEY" not in os.environ or "GOOGLE_SEARCH_CX" not in os.environ:
        print("错误：请先设置 GOOGLE_SEARCH_API_KEY 和 GOOGLE_SEARCH_CX 环境变量！")
    else:
        # --- 1. 定义文件和文件夹路径 ---
      
        project_base_path = os.path.dirname(os.path.abspath(__file__))

        input_folder = 'input'
        output_folder = 'output'
        
        input_filename = 'Amap_poicode.csv'
        output_filename = 'Amap_operating_hours.csv'
        
        input_csv_path = os.path.join(project_base_path, input_folder, input_filename)
        output_csv_path = os.path.join(project_base_path, output_folder, output_filename)
        
        output_dir = os.path.dirname(output_csv_path)
        os.makedirs(output_dir, exist_ok=True)

        poi_list_to_process = []
        
        print(f"--- 正在从 {input_csv_path} 文件读取POI列表... ---")
        try:
            # --- 2. 读取输入的CSV文件 ---
            with open(input_csv_path, mode='r', encoding='ANSI') as infile:
                reader = csv.reader(infile)
                for row in reader:
                    if not row: continue
                    full_line = " ".join(row[1:])
                    poi_list_to_process.append(full_line)
            
            print(f"--- 成功读取 {len(poi_list_to_process)} 条POI数据 ---")
            
            # --- 3. 调用核心函数 ---
            operating_hours_data = get_poi_operating_hours(poi_list_to_process)

            # --- 4. 将JSON结果写入新的CSV文件 ---
            if operating_hours_data:
                print(f"--- 正在将结果写入新的CSV文件: {output_csv_path} ---")
                
                first_item = operating_hours_data[0]
                base_headers = [key for key in first_item.keys() if key != 'Operating_Status_HK']
                time_headers = list(first_item.get('Operating_Status_HK', {}).keys())
                headers = base_headers + time_headers

                with open(output_csv_path, mode='w', newline='', encoding='utf-8-sig') as outfile:
                    writer = csv.DictWriter(outfile, fieldnames=headers)
                    writer.writeheader()
                    for poi_data in operating_hours_data:
                        time_status = poi_data.pop('Operating_Status_HK', {})
                        row_to_write = {**poi_data, **time_status}
                        writer.writerow(row_to_write)

                print(f"--- 成功将 {len(operating_hours_data)} 条结果保存至 {output_csv_path} ---")
            else:
                print("--- 没有获取到任何结果，不生成输出文件。---")

        except FileNotFoundError:
            print(f"错误：找不到输入文件 '{input_csv_path}'。请检查文件是否存在于 'input' 文件夹中。")
        except Exception as e:
            print(f"读取或处理文件时发生未知错误: {e}")
