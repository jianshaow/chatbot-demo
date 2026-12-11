# llama-index

Demo how to use LlamaIndex.

## Docker Environment

~~~ shell
docker run --name llamaindex-demo -it --rm --gpus all \
           -v $HOME/.cache:/home/devel/.cache \
           -v $PWD:/workspaces/llama-index \
           jianshao/li-app-dev:latest bash
~~~
