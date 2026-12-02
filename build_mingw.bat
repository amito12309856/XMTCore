@echo off
set ARCH=native
set MTUNE=native
set OUT=XMTCore.exe
if /I "%1"=="generic" (
  set ARCH=x86-64
  set MTUNE=generic
  set OUT=XMTCore-generic.exe
)
gcc -O3 -DNDEBUG -Isrc/fathom -c src/fathom/tbprobe.c -o tbprobe.o
g++ -O3 -std=c++17 -march=%ARCH% -mtune=%MTUNE% -flto -DNDEBUG -static -Isrc/fathom -o %OUT% src/chess.cpp src/eval.cpp src/nn.cpp src/nnue.cpp src/search.cpp src/syzygy.cpp src/main.cpp tbprobe.o -pthread
del tbprobe.o
