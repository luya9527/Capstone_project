from django import template

register = template.Library()

@register.filter(name='zip')
def zip_lists(a, b):
    """将两个列表按索引配对"""
    return zip(a, b)
