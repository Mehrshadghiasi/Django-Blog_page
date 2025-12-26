

from typing import Any, Dict
from django.views.generic import View, CreateView, DetailView, FormView
from django.views.generic.edit import UpdateView, DeleteView
from .models import Post
from .forms import PostForm, CommentForm
from django.urls import reverse_lazy, reverse
from django.core.paginator import Paginator
from django.shortcuts import render
from django.views.generic.detail import SingleObjectMixin
import os
import joblib

class HomeView(View):
    template_name = 'home.html'
    paginate_by = 1

    def get(self, request):
        posts = Post.objects.all()
        paginator = Paginator(posts, self.paginate_by)
        page_number = request.GET.get('page')
        page_obj = paginator.get_page(page_number)
        context = {'post_list': page_obj}
        return render(request, self.template_name, context)

class CommentGet(DetailView):
    model = Post
    template_name = 'post_single.html'

    def get_context_data(self, **kwargs):
        context = super().get_context_data(**kwargs)
        context["form"] = CommentForm()
        return context

class CommentPost(SingleObjectMixin, FormView):
    model = Post
    form_class = CommentForm
    template_name = "post_single.html"

    # مدیریت خطا
    try:
        model_path = os.path.join(os.path.dirname(__file__), "comment_filter_model.joblib")
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"فایل مدل در مسیر {model_path} پیدا نشد!")
        ml_model = joblib.load(model_path)
    except Exception as e:
        ml_model = None
        print(f"خطا در لود مدل: {e}")

    def post(self, request, *args, **kwargs):
        self.object = self.get_object()
        return super().post(request, *args, **kwargs)

    def form_valid(self, form):
        comment = form.save(commit=False)
        comment.post = self.object
        comment.author = self.request.user

        # تحلیل هوش مصنوعی
        if not self.ml_model:
            form.add_error("body", " خطا در سیستم فیلتر کامنت. لطفاً بعداً تلاش کنید.")
            return self.form_invalid(form)

        text = comment.body.strip()  # بدون نیاز به نرمال‌سازی
        prediction = self.ml_model.predict([text])[0]  # برمی‌گردونه: 'clean' یا 'bad'

        if prediction != "clean":
            form.add_error("body", " کامنت شما حاوی محتوای نامناسب است و نمی‌تواند ذخیره شود.")
            return self.form_invalid(form)

        comment.save()
        return super().form_valid(form)

    def get_success_url(self):
        post = self.get_object()
        return reverse("post_detail", kwargs={'pk': post.pk})

class PostDetailView(View):
    def get(self, request, *args, **kwargs):
        view = CommentGet.as_view()
        return view(request, *args, **kwargs)

    def post(self, request, *args, **kwargs):
        view = CommentPost.as_view()
        return view(request, *args, **kwargs)

class PostNewView(CreateView):
    model = Post
    template_name = 'post_new.html'
    form_class = PostForm
    success_url = reverse_lazy('home')

class PostUpdateView(UpdateView):
    model = Post
    template_name = 'post_update.html'
    fields = ['title', 'excerpt', 'body', 'photo']

class PostDeleteView(DeleteView):
    model = Post
    template_name = 'post_delete.html'
    success_url = reverse_lazy('home')