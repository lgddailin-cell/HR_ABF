def process_file(input_path, output_path):
# WN18RR实体名称后面有一段文字描述，如果只用实体名称，这是参考处理方式
    try:

        with open(input_path, 'r', encoding='utf-8') as infile,    open(output_path, 'w', encoding='utf-8') as outfile:

            

            for line in infile:

                # 去掉行尾换行符并检查是否为空行

                line = line.strip()

                if not line:

                    continue

                

                # 步骤 1: 拆分 ID 和 后续部分 (假设是以制表符分隔)



                parts = line.split('\t')

                

                if len(parts) >= 2:

                    id_val = parts[0]

                    content = parts[1]

                    

                    # 步骤 2: 只保留逗号前面的实体名称

                    entity_name = content.split(',')[0].strip()

                    

                    # 步骤 3: 写入新文件

                    outfile.write(f"{id_val}\t{entity_name}\n")

        

        print(f"处理完成！结果已保存至: {output_path}")



    except FileNotFoundError:

        print("错误：找不到输入文件，请检查路径。")



# 使用示例

process_file('entity2text.txt', 'output.txt')
