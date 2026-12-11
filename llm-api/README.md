# llm-api

Demo how to use llm api.

## Docker Environment

~~~ shell
docker run --name llm-demo -it --rm --gpus all \
           -v $HOME/.cache:/home/devel/.cache \
           -v $PWD:/workspaces/llama-index \
           jianshao/llm-app-dev:latest bash
~~~
