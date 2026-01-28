#!/bin/bash
set -e

length=1000
model="gemini"
activate_prob="0.8"
log_dir="logs_${length}_nips_${model}_${activate_prob}"

rm -rf "$log_dir"
mkdir -p "$log_dir"

user_db_path="${log_dir}/user_${length}.db"
forum_db_path="${log_dir}/forum_${length}.db"

echo "=== 自动数据库设置 ==="

if [[ ! -s "$user_db_path" ]]; then
    echo "用户数据库不存在或为空，从模板复制..."
    if [[ -f "data/sys_${length}.db" ]]; then
        cp "data/sys_${length}.db" "$user_db_path"
        echo "✅ 复制用户数据库完成"
    else
        echo "❌ 找不到模板数据库"
        exit 1
    fi
else
    echo "✅ 用户数据库已存在"
fi

timestamp=$(date +%Y%m%d_%H%M%S)
log_file="${log_dir}/simulation_${timestamp}.log"

python simulation.py \
  --log_dir "$log_dir" \
  --forum_db "$forum_db_path" \
  --user_db "$user_db_path" \
  --user_graph_save_name "user_graph_${log_dir}" \
  --start_date "2023-06-15" \
  --end_date "2023-08-15" \
  --max_workers 32 \
  --config_path "./config/api.yaml" \
  --activate_prob "$activate_prob" \
  2>&1 | tee "$log_file"

