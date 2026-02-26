@echo off
echo ========================================
echo DeepTalk 临床心理访谈系统 - 启动脚本
echo ========================================
echo.

REM 检查Python是否安装
python --version >nul 2>&1
if errorlevel 1 (
    echo [错误] 未检测到Python，请先安装Python 3.8+
    pause
    exit /b 1
)

echo [1/3] 安装依赖...
pip install -r requirements.txt -q

if errorlevel 1 (
    echo [错误] 依赖安装失败
    pause
    exit /b 1
)

echo [2/3] 依赖安装完成！
echo.
echo [3/3] 启动服务器...
echo.
echo ========================================
echo 服务器启动成功！
echo 请在浏览器中打开: http://localhost:5000
echo ========================================
echo.

python app.py

pause
