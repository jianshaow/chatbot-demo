# langchain

Demo how to use LangChain.

## Docker Environment

~~~ shell
docker run --name langchain-demo -it --rm --gpus all \
           -v $HOME/.cache:/home/devel/.cache -v $PWD:/workspaces/langchain \
           jianshao/lc-app-dev:latest bash
~~~